"""Amounts of money stored as integer cents."""

import re

AMOUNT_PATTERN = re.compile(r"^-?\d+(\.\d{1,2})?$")


class MoneyError(ValueError):
    """The text is not a valid amount."""


def parse_amount(text: str) -> int:
    """Convert '12.50' to 1250 cents.

    Accepts an optional minus sign, thousands separators ('1,234.50') and at
    most two decimal places. Surrounding whitespace is ignored.
    """
    cleaned = text.strip().replace(",", "")
    if not AMOUNT_PATTERN.match(cleaned):
        raise MoneyError(f"not an amount: {text!r}")
    negative = cleaned.startswith("-")
    whole, _, fraction = cleaned.lstrip("-").partition(".")
    cents = int(whole) * 100 + int(fraction.ljust(2, "0"))
    return -cents if negative else cents


def format_amount(cents: int) -> str:
    """Convert 123456 to '1,234.56' and -5 to '-0.05'."""
    sign = "-" if cents < 0 else ""
    whole, fraction = divmod(abs(cents), 100)
    return f"{sign}{whole:,}.{fraction:02d}"
