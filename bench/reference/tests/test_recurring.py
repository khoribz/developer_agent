from datetime import date

from ledger.models import Transaction
from ledger.recurring import Recurring, find_recurring


def monthly(description: str, amount: int, *days: date) -> list[Transaction]:
    return [Transaction(day, description, amount, "bills") for day in days]


def test_finds_monthly_payment() -> None:
    items = monthly("NETFLIX  com", -1599, date(2025, 9, 5), date(2025, 10, 5), date(2025, 11, 5))

    assert find_recurring(items) == [
        Recurring("netflix com", -1599, 3, date(2025, 11, 5), date(2025, 12, 5))
    ]


def test_needs_three_payments() -> None:
    assert find_recurring(monthly("gym", -3900, date(2025, 9, 1), date(2025, 10, 1))) == []


def test_ignores_income() -> None:
    items = monthly("salary", 320000, date(2025, 9, 1), date(2025, 10, 1), date(2025, 11, 1))

    assert find_recurring(items) == []


def test_next_day_is_clamped_to_month_end() -> None:
    items = monthly("rent", -95000, date(2025, 11, 30), date(2025, 12, 31), date(2026, 1, 31))

    [payment] = find_recurring(items)

    assert payment.next_day == date(2026, 2, 28)
