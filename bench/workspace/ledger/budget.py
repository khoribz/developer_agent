"""Monthly spending limits per category."""

from dataclasses import dataclass

from ledger.money import MoneyError, parse_amount

WARNING_PERCENT = 80


class LimitsFormatError(ValueError):
    """The limits file cannot be read. The message names the line."""


@dataclass(frozen=True)
class BudgetStatus:
    category: str
    limit: int
    spent: int
    state: str
    """'ok', 'warning' or 'over'."""

    @property
    def remaining(self) -> int:
        return self.limit - self.spent


def parse_limits(text: str) -> dict[str, int]:
    """Read limits from lines 'category: amount', in cents.

    '#' starts a comment. Blank lines are skipped. Categories are lowercase.
    """
    limits: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        category, separator, amount = line.partition(":")
        if not separator or not category.strip():
            raise LimitsFormatError(f"line {number}: expected 'category: amount'")
        try:
            limits[category.strip().lower()] = parse_amount(amount)
        except MoneyError as error:
            raise LimitsFormatError(f"line {number}: {error}") from None
    return limits


def check_budgets(spending: dict[str, int], limits: dict[str, int]) -> list[BudgetStatus]:
    """Compare a month's spending with the limits, sorted by category.

    - 'over': spent more than the limit;
    - 'warning': spent at least 80% of the limit, but not more than the limit;
    - 'ok': otherwise.

    Categories without a limit are not reported. A category with a limit and
    no spending is 'ok'.
    """
    statuses = []
    for category in sorted(limits):
        limit = limits[category]
        spent = spending.get(category, 0)
        if spent >= limit:
            state = "over"
        elif spent * 100 >= limit * WARNING_PERCENT:
            state = "warning"
        else:
            state = "ok"
        statuses.append(BudgetStatus(category, limit, spent, state))
    return statuses
