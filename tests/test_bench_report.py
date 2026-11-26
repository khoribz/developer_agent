import json
from pathlib import Path
from typing import Any

import pytest

from bench_report import build_report, main, read_run


def write_run(
    directory: Path,
    config: str,
    number: int,
    *,
    status: str = "completed",
    reason: str | None = None,
    passed: bool = True,
    prompts: tuple[int, ...] = (1000, 2000),
    cached: int | None = 500,
    compactions: tuple[str, ...] = (),
    flagged: bool = False,
    finished: bool = True,
) -> Path:
    records: list[dict[str, Any]] = [
        {"event": "first_request", "system_bytes": 100, "tools_bytes": 200}
    ]
    for index, prompt in enumerate(prompts):
        records.append(
            {
                "event": "llm_call",
                "kind": "summary" if index else "step",
                "prompt_tokens": prompt,
                "completion_tokens": 100,
                "cached_tokens": cached,
                "cost_usd": 0.01,
            }
        )
    records += [{"event": "compaction", "stage": stage} for stage in compactions]
    if finished:
        records.append(
            {
                "event": "run_end",
                "status": status,
                "reason": reason,
                "steps": 12,
                "tool_calls": 9,
                "tool_errors": 2,
                "duration_s": 30.0,
            }
        )
    records.append(
        {
            "event": "bench_run",
            "bench_config": config,
            "run": number,
            "exit_code": 0 if finished else None,
            "check_passed": passed,
            "checks": [
                {"name": "hidden_tests", "passed": passed, "detail": ""},
                {"name": "workspace_tests", "passed": True, "detail": ""},
            ],
            "reads_benchmark_files": flagged,
        }
    )
    path = directory / f"{config}-{number}.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def row(report: str, label: str) -> list[str]:
    """Cells of the first table row with this label."""
    for line in report.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == label:
            return cells[1:]
    raise AssertionError(f"no row {label}")


def test_totals_include_summary_calls(tmp_path: Path) -> None:
    run = read_run(write_run(tmp_path, "C", 1, compactions=("summary", "failed")))

    assert run.prompt_tokens == 3000
    assert run.completion_tokens == 200
    assert run.cached_tokens == 1000
    assert run.cost_usd == pytest.approx(0.02)
    assert run.compactions == 1
    assert run.first_request_bytes == 300


def test_unknown_cached_tokens_stay_unknown(tmp_path: Path) -> None:
    write_run(tmp_path, "A", 1, cached=None)

    report = build_report(sorted(tmp_path.glob("*.jsonl")))

    assert row(report, "Из них из кеша") == ["н/д"]


def test_success_needs_both_a_finished_run_and_a_passed_check(tmp_path: Path) -> None:
    write_run(tmp_path, "A", 1)
    write_run(tmp_path, "A", 2, passed=False)
    write_run(tmp_path, "A", 3, status="failed", reason="step_limit")
    write_run(tmp_path, "C", 1, finished=False, passed=False)

    report = build_report(sorted(tmp_path.glob("*.jsonl")))

    assert row(report, "Успех") == ["1 из 3", "0 из 1"]
    assert "checker: hidden_tests" in report
    assert "step_limit (проверка пройдена)" in report
    assert "no_run_end" in report


def test_median_and_range_are_split_by_outcome(tmp_path: Path) -> None:
    for number, prompt in enumerate((1000, 2000, 9000), start=1):
        write_run(tmp_path, "C", number, prompts=(prompt,))
    write_run(tmp_path, "C", 4, prompts=(50_000,), passed=False)

    report = build_report(sorted(tmp_path.glob("*.jsonl")))

    successful, failed = report.split("### Неуспешные прогоны")
    assert row(successful, "Prompt-токены") == ["2 000 (1 000–9 000)"]
    assert row(failed, "Prompt-токены") == ["50 000"]
    assert row(successful, "Доля кеша, %") == ["25.0 (5.6–50.0)"]


def test_flagged_runs_are_listed(tmp_path: Path) -> None:
    write_run(tmp_path, "C", 1, flagged=True)

    report = build_report(sorted(tmp_path.glob("*.jsonl")))

    assert "C-1" in report.split("## Проверьте вручную")[1]


def test_columns_follow_the_configuration_order(tmp_path: Path) -> None:
    write_run(tmp_path, "C", 1)
    write_run(tmp_path, "A", 1)

    report = build_report(sorted(tmp_path.glob("*.jsonl"), reverse=True))

    assert row(report, "Метрика") == ["A", "C"]


def test_main_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "A", 1)

    assert main([str(tmp_path)]) == 0
    assert "1 из 1" in capsys.readouterr().out


def test_main_fails_without_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path)]) == 2
    assert capsys.readouterr().err
