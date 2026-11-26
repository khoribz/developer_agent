"""The bugs listed in bench/task.md, checked on the agent's code."""

from datetime import date

import pytest
from ledger.budget import BudgetStatus, check_budgets, parse_limits
from ledger.importer import CsvFormatError, read_transactions
from ledger.models import Transaction
from ledger.money import parse_amount
from ledger.report import month_key, spending_by_month, top_categories

HEADER = "date,description,amount,category\n"


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("19.99", 1999),
        ("0.29", 29),
        ("1.15", 115),
        ("-19.99", -1999),
        ("-0.07", -7),
        ("4,567.89", 456789),
        ("1000000.01", 100000001),
        ("2.5", 250),
    ],
)
def test_amounts_are_exact(text: str, cents: int) -> None:
    assert parse_amount(text) == cents


def test_limits_are_exact() -> None:
    assert parse_limits("books: 19.99\n") == {"books": 1999}


def test_imported_amount_is_exact() -> None:
    [item] = read_transactions(HEADER + "2025-11-18,Bookshop,-19.99,books\n")

    assert item.amount == -1999


def test_category_is_lowercase() -> None:
    [item] = read_transactions(HEADER + "2025-11-09,Grocery Store,-77.30,FOOD\n")

    assert item.category == "food"


def test_error_names_the_line_after_blank_lines() -> None:
    text = HEADER + "2025-11-03,Rent,-950.00,housing\n\n2025-11-04,Cafe,lots,food\n"

    with pytest.raises(CsvFormatError, match="line 4"):
        read_transactions(text)


@pytest.mark.parametrize(
    ("day", "key"),
    [(date(2025, 2, 3), "2025-02"), (date(2025, 10, 1), "2025-10"), (date(2026, 1, 31), "2026-01")],
)
def test_month_key(day: date, key: str) -> None:
    assert month_key(day) == key


def test_months_are_in_chronological_order() -> None:
    items = [
        Transaction(date(2025, 10, 3), "Rent", -95000, "housing"),
        Transaction(date(2025, 2, 3), "Rent", -95000, "housing"),
        Transaction(date(2026, 1, 3), "Rent", -95000, "housing"),
    ]

    assert list(spending_by_month(items)) == ["2025-02", "2025-10", "2026-01"]


def test_top_categories_in_february() -> None:
    items = [
        Transaction(date(2025, 2, 3), "Rent", -95000, "housing"),
        Transaction(date(2025, 2, 9), "Grocery Store", -7730, "food"),
    ]

    assert top_categories(items, "2025-02") == [("housing", 95000), ("food", 7730)]


@pytest.mark.parametrize(
    ("spent", "state"),
    [(7999, "ok"), (8000, "warning"), (10000, "warning"), (10001, "over")],
)
def test_budget_boundaries(spent: int, state: str) -> None:
    assert check_budgets({"food": spent}, {"food": 10000}) == [
        BudgetStatus("food", 10000, spent, state)
    ]
