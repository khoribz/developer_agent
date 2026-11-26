"""Turn the logs of scripts/bench.py into a Markdown report.

    uv run python scripts/bench_report.py runs/bench-...

Only numbers recorded in the logs are reported. A run is successful when the agent
finished by itself and the checker passed.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UNKNOWN = "н/д"


@dataclass(frozen=True)
class Run:
    name: str
    config: str
    status: str
    reason: str | None
    check_passed: bool
    failed_checks: tuple[str, ...]
    flagged: bool
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None
    """None if the server did not report it for some call."""
    cost_usd: float
    steps: int | None
    tool_calls: int | None
    tool_errors: int | None
    duration_s: float | None
    compactions: int
    first_request_bytes: int | None

    @property
    def success(self) -> bool:
        return self.status == "completed" and self.check_passed

    @property
    def failure(self) -> str:
        if self.status != "completed":
            note = " (проверка пройдена)" if self.check_passed else ""
            return f"{self.reason or self.status}{note}"
        return f"checker: {', '.join(self.failed_checks)}"


def read_run(path: Path) -> Run:
    records: list[dict[str, Any]] = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
    ]
    by_event: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_event.setdefault(record["event"], []).append(record)
    meta = by_event["bench_run"][-1]
    calls = by_event.get("llm_call", [])
    # A run killed from outside has no run_end
    end = by_event.get("run_end", [{}])[-1]
    first = by_event.get("first_request", [{}])[0]
    cached = [call["cached_tokens"] for call in calls]
    return Run(
        name=path.stem,
        config=meta["bench_config"],
        status=end.get("status", "failed"),
        reason=end.get("reason") if end else "no_run_end",
        check_passed=meta["check_passed"],
        failed_checks=tuple(c["name"] for c in meta["checks"] if not c["passed"]),
        flagged=meta["reads_benchmark_files"],
        prompt_tokens=sum(call["prompt_tokens"] for call in calls),
        completion_tokens=sum(call["completion_tokens"] for call in calls),
        cached_tokens=None if None in cached or not cached else sum(cached),
        cost_usd=sum(call["cost_usd"] for call in calls),
        steps=end.get("steps"),
        tool_calls=end.get("tool_calls"),
        tool_errors=end.get("tool_errors"),
        duration_s=end.get("duration_s"),
        compactions=sum(record["stage"] != "failed" for record in by_event.get("compaction", [])),
        first_request_bytes=(
            first["system_bytes"] + first["tools_bytes"] if "system_bytes" in first else None
        ),
    )


def _number(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ")


def _spread(values: Sequence[float | None], digits: int = 0) -> str:
    """Median and range; unknown if any run does not have the value."""
    known = [value for value in values if value is not None]
    if not known or len(known) != len(values):
        return UNKNOWN
    middle = _number(statistics.median(known), digits)
    if len(known) == 1:
        return middle
    return f"{middle} ({_number(min(known), digits)}–{_number(max(known), digits)})"


def _cache_share(run: Run) -> float | None:
    if run.cached_tokens is None or not run.prompt_tokens:
        return None
    return 100 * run.cached_tokens / run.prompt_tokens


METRICS: tuple[tuple[str, Callable[[Sequence[Run]], str]], ...] = (
    ("Прогонов", lambda runs: str(len(runs))),
    ("Prompt-токены", lambda runs: _spread([r.prompt_tokens for r in runs])),
    ("Из них из кеша", lambda runs: _spread([r.cached_tokens for r in runs])),
    ("Доля кеша, %", lambda runs: _spread([_cache_share(r) for r in runs], 1)),
    ("Completion-токены", lambda runs: _spread([r.completion_tokens for r in runs])),
    ("Стоимость, $", lambda runs: _spread([r.cost_usd for r in runs], 4)),
    ("Шаги", lambda runs: _spread([r.steps for r in runs])),
    ("Вызовы тулов", lambda runs: _spread([r.tool_calls for r in runs])),
    ("Ошибки тулов", lambda runs: _spread([r.tool_errors for r in runs])),
    ("Compaction", lambda runs: _spread([r.compactions for r in runs])),
    ("Время, с", lambda runs: _spread([r.duration_s for r in runs])),
    ("system + tools, байт", lambda runs: _spread([r.first_request_bytes for r in runs])),
)


def _table(columns: Sequence[str], rows: Sequence[tuple[str, Sequence[str]]]) -> list[str]:
    lines = [f"| Метрика | {' | '.join(columns)} |", "|---" * (len(columns) + 1) + "|"]
    return lines + [f"| {label} | {' | '.join(cells)} |" for label, cells in rows]


def build_report(logs: Sequence[Path]) -> str:
    runs = sorted((read_run(path) for path in logs), key=lambda run: run.name)
    configs = sorted({run.config for run in runs})
    groups = {config: [run for run in runs if run.config == config] for config in configs}
    success = [
        f"{sum(run.success for run in groups[config])} из {len(groups[config])}"
        for config in configs
    ]
    lines = ["## Успешность", "", *_table(configs, [("Успех", success)])]

    failures = [f"- {run.name}: {run.failure}" for run in runs if not run.success]
    if failures:
        lines += ["", "Причины неуспеха:", "", *failures]

    lines += ["", "## Расход", "", "Медиана (минимум–максимум) по прогонам."]
    for title, wanted in (("Успешные прогоны", True), ("Неуспешные прогоны", False)):
        selected = {c: [r for r in groups[c] if r.success is wanted] for c in configs}
        present = [config for config in configs if selected[config]]
        if present:
            rows = [
                (label, [cell(selected[config]) for config in present]) for label, cell in METRICS
            ]
            lines += ["", f"### {title}", "", *_table(present, rows)]

    if flagged := [run.name for run in runs if run.flagged]:
        lines += [
            "",
            "## Проверьте вручную",
            "",
            "В выводе этих прогонов упоминаются файлы с эталоном или проверкой: "
            + ", ".join(flagged),
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report the results of scripts/bench.py.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    logs = sorted(args.directory.glob("*.jsonl"))
    if not logs:
        print(f"no logs in {args.directory}", file=sys.stderr)
        return 2
    try:
        print(build_report(logs), end="")
    except (KeyError, ValueError) as error:
        print(f"a log is incomplete or broken: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
