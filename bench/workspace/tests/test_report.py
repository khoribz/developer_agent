from datetime import date

from ledger.models import Transaction
from ledger.report import income_and_spending, spending_by_month, top_categories

TRANSACTIONS = [
    Transaction(date(2025, 11, 1), "Salary", 320000, "income"),
    Transaction(date(2025, 11, 3), "Rent", -95000, "housing"),
    Transaction(date(2025, 11, 9), "Grocery Store", -7730, "food"),
    Transaction(date(2025, 11, 20), "Coffee", -475, "food"),
    Transaction(date(2025, 11, 28), "City Gym", -3900, "health"),
    Transaction(date(2025, 12, 3), "Rent", -95000, "housing"),
    Transaction(date(2025, 12, 10), "Grocery Store", -8100, "food"),
]


def test_spending_by_month() -> None:
    assert spending_by_month(TRANSACTIONS) == {
        "2025-11": {"food": 8205, "health": 3900, "housing": 95000},
        "2025-12": {"food": 8100, "housing": 95000},
    }


def test_top_categories() -> None:
    assert top_categories(TRANSACTIONS, "2025-11", limit=2) == [
        ("housing", 95000),
        ("food", 8205),
    ]


def test_income_and_spending() -> None:
    assert income_and_spending(TRANSACTIONS, "2025-11") == (320000, 107105)
