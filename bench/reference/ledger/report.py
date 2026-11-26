"""Monthly summaries of spending and income."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import date

from ledger.models import Transaction


def month_key(day: date) -> str:
    """The month of `day` as 'YYYY-MM', for example '2026-03'."""
    return f"{day.year:04d}-{day.month:02d}"


def spending_by_month(transactions: Iterable[Transaction]) -> dict[str, dict[str, int]]:
    """Spending per month and category, in cents, as positive numbers.

    Income is ignored. Months are in chronological order; the categories of a
    month are sorted by name.
    """
    totals: defaultdict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    for item in transactions:
        if item.is_expense:
            totals[month_key(item.day)][item.category] -= item.amount
    return {month: dict(sorted(totals[month].items())) for month in sorted(totals)}


def top_categories(
    transactions: Iterable[Transaction], month: str, limit: int = 3
) -> list[tuple[str, int]]:
    """Categories with the most spending in `month` ('YYYY-MM'), largest first.

    Ties are broken by category name.
    """
    spending = spending_by_month(transactions).get(month, {})
    ranked = sorted(spending.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:limit]


def income_and_spending(transactions: Iterable[Transaction], month: str) -> tuple[int, int]:
    """Total income and total spending in `month`, both as positive cents."""
    income = spending = 0
    for item in transactions:
        if month_key(item.day) != month:
            continue
        if item.is_expense:
            spending -= item.amount
        else:
            income += item.amount
    return income, spending
