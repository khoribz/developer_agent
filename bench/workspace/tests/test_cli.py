from pathlib import Path

import pytest
from ledger.cli import main

CSV = """date,description,amount,category
2025-11-01,Salary,3200,income
2025-11-03,Rent,-950.00,housing
2025-11-09,Grocery Store,-77.30,food
2025-12-03,Rent,-950.00,housing
"""


@pytest.fixture
def statement(tmp_path: Path) -> Path:
    path = tmp_path / "statement.csv"
    path.write_text(CSV, encoding="utf-8")
    return path


def test_report(statement: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", str(statement)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "2025-11",
        "  food                    77.30",
        "  housing                950.00",
        "2025-12",
        "  housing                950.00",
    ]


def test_budget(statement: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    limits = tmp_path / "limits.txt"
    limits.write_text("food: 200\nhousing: 900\n", encoding="utf-8")

    assert main(["budget", str(statement), str(limits), "--month", "2025-11"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "food                    77.30 of       200.00  ok",
        "housing                950.00 of       900.00  over",
    ]


def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", str(tmp_path / "nope.csv")]) == 1

    assert capsys.readouterr().err.startswith("error: ")
