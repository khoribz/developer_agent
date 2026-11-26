"""find_recurring and the `recurring` command, as specified in docs/recurring.md."""

from dataclasses import fields
from datetime import date
from pathlib import Path

import pytest
from ledger.cli import main
from ledger.models import Transaction
from ledger.recurring import Recurring, find_recurring


def series(description: str, amount: int, *days: date) -> list[Transaction]:
    return [Transaction(day, description, amount, "bills") for day in days]


def test_recurring_fields() -> None:
    names = [field.name for field in fields(Recurring)]

    assert names == ["description", "amount", "count", "last_day", "next_day"]


def test_monthly_payment() -> None:
    items = series("Netflix com", -1599, date(2025, 9, 5), date(2025, 10, 5), date(2025, 11, 5))

    assert find_recurring(items) == [
        Recurring("netflix com", -1599, 3, date(2025, 11, 5), date(2025, 12, 5))
    ]


def test_description_is_normalized() -> None:
    items = [
        Transaction(date(2025, 9, 5), "  NETFLIX   Com ", -1599, "entertainment"),
        Transaction(date(2025, 10, 5), "netflix com", -1599, "entertainment"),
        Transaction(date(2025, 11, 5), "Netflix\tcom", -1599, "entertainment"),
    ]

    [payment] = find_recurring(items)

    assert payment.description == "netflix com"
    assert payment.count == 3


def test_input_order_does_not_matter() -> None:
    items = series("gym", -3900, date(2025, 11, 28), date(2025, 9, 28), date(2025, 10, 28))

    [payment] = find_recurring(items)

    assert payment.last_day == date(2025, 11, 28)


def test_two_payments_are_not_enough() -> None:
    assert find_recurring(series("gym", -3900, date(2025, 9, 1), date(2025, 10, 1))) == []


def test_income_is_ignored() -> None:
    items = series("salary", 320000, date(2025, 9, 1), date(2025, 10, 1), date(2025, 11, 1))

    assert find_recurring(items) == []


def test_different_amounts_are_different_groups() -> None:
    items = series("gym", -3900, date(2025, 9, 1), date(2025, 10, 1)) + series(
        "gym", -4200, date(2025, 11, 1)
    )

    assert find_recurring(items) == []


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        ((date(2025, 1, 1), date(2025, 1, 26), date(2025, 2, 20)), True),  # gaps 25, 25
        ((date(2025, 1, 1), date(2025, 2, 5), date(2025, 3, 12)), True),  # gaps 35, 35
        ((date(2025, 1, 1), date(2025, 1, 25), date(2025, 2, 20)), False),  # gap 24
        ((date(2025, 1, 1), date(2025, 2, 6), date(2025, 3, 8)), False),  # gap 36
        ((date(2025, 1, 1), date(2025, 2, 1), date(2025, 2, 1)), False),  # same day
        ((date(2025, 1, 1), date(2025, 2, 1), date(2025, 4, 1)), False),  # a month skipped
    ],
)
def test_gaps(days: tuple[date, ...], expected: bool) -> None:
    assert bool(find_recurring(series("rent", -95000, *days))) is expected


@pytest.mark.parametrize(
    ("last", "following"),
    [
        (date(2026, 1, 31), date(2026, 2, 28)),
        (date(2028, 1, 30), date(2028, 2, 29)),
        (date(2026, 12, 15), date(2027, 1, 15)),
        (date(2026, 3, 31), date(2026, 4, 30)),
    ],
)
def test_next_day(last: date, following: date) -> None:
    earlier = [date.fromordinal(last.toordinal() - 60), date.fromordinal(last.toordinal() - 30)]

    [payment] = find_recurring(series("rent", -95000, *earlier, last))

    assert payment.next_day == following


def test_sorted_by_next_day_then_description_then_amount() -> None:
    items = (
        series("water", -2000, date(2025, 9, 10), date(2025, 10, 10), date(2025, 11, 10))
        + series("gym", -3900, date(2025, 9, 10), date(2025, 10, 10), date(2025, 11, 10))
        + series("gym", -1000, date(2025, 9, 10), date(2025, 10, 10), date(2025, 11, 10))
        + series("rent", -95000, date(2025, 9, 3), date(2025, 10, 3), date(2025, 11, 3))
    )

    result = [(item.description, item.amount) for item in find_recurring(items)]

    assert result == [("rent", -95000), ("gym", -3900), ("gym", -1000), ("water", -2000)]


def test_empty() -> None:
    assert find_recurring([]) == []


CSV = """date,description,amount,category
2025-09-05,NETFLIX COM,-15.99,entertainment
2025-09-28,City Gym,-39.00,health
2025-10-05,Netflix  com,-15.99,entertainment
2025-10-28,City Gym,-39.00,health
2025-11-05,netflix com,-15.99,entertainment
2025-11-28,City Gym,-39.00,health
2025-11-30,Bookshop,-19.99,books
"""


def test_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "statement.csv"
    path.write_text(CSV, encoding="utf-8")

    assert main(["recurring", str(path)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "2025-12-05 | netflix com | 15.99",
        "2025-12-28 | city gym | 39.00",
    ]


def test_command_without_payments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "statement.csv"
    path.write_text("date,description,amount,category\n", encoding="utf-8")

    assert main(["recurring", str(path)]) == 0

    assert capsys.readouterr().out.strip() == "no recurring payments"


def test_command_with_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["recurring", str(tmp_path / "nope.csv")]) == 1

    assert capsys.readouterr().err.startswith("error: ")
