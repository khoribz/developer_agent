"""Transactions as the rest of the package sees them."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Transaction:
    """One line of a bank statement.

    `amount` is in cents: negative for spending, positive for income.
    `category` is always lowercase.
    """

    day: date
    description: str
    amount: int
    category: str

    @property
    def is_expense(self) -> bool:
        return self.amount < 0
