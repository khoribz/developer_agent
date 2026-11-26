"""Recurring payments, as specified in docs/recurring.md."""

import calendar
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

from ledger.models import Transaction

MIN_COUNT = 3
MIN_GAP_DAYS = 25
MAX_GAP_DAYS = 35


@dataclass(frozen=True)
class Recurring:
    description: str
    amount: int
    count: int
    last_day: date
    next_day: date


def normalize(description: str) -> str:
    return " ".join(description.lower().split())


def add_month(day: date) -> date:
    year, month = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last))


def is_monthly(days: list[date]) -> bool:
    gaps = [(later - earlier).days for earlier, later in zip(days, days[1:], strict=False)]
    return len(days) >= MIN_COUNT and all(MIN_GAP_DAYS <= gap <= MAX_GAP_DAYS for gap in gaps)


def find_recurring(transactions: Iterable[Transaction]) -> list[Recurring]:
    groups: defaultdict[tuple[str, int], list[date]] = defaultdict(list)
    for item in transactions:
        if item.is_expense:
            groups[normalize(item.description), item.amount].append(item.day)

    found = []
    for (description, amount), days in groups.items():
        days.sort()
        if is_monthly(days):
            found.append(Recurring(description, amount, len(days), days[-1], add_month(days[-1])))
    return sorted(found, key=lambda item: (item.next_day, item.description, item.amount))
