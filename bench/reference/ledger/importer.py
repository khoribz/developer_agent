"""Read transactions from the bank's CSV export."""

import csv
import io
from datetime import date
from pathlib import Path

from ledger.models import Transaction
from ledger.money import MoneyError, parse_amount

COLUMNS = ("date", "description", "amount", "category")
DEFAULT_CATEGORY = "uncategorized"


class CsvFormatError(ValueError):
    """A line of the file cannot be read. The message names the line."""


def read_transactions(text: str) -> list[Transaction]:
    """Parse CSV text with the header `date,description,amount,category`.

    - `date` is ISO 8601, for example 2026-03-14.
    - `amount` is parsed by `ledger.money.parse_amount`.
    - `category` may be empty: it becomes 'uncategorized'. Categories are
      case-insensitive and are stored in lowercase.
    - Blank lines are skipped.
    - Errors name the line of the file; the header is line 1.
    """
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None or tuple(cell.strip().lower() for cell in header) != COLUMNS:
        raise CsvFormatError(f"line 1: expected the header {','.join(COLUMNS)}")

    transactions = []
    for row in reader:
        line = reader.line_num
        if not any(cell.strip() for cell in row):
            continue
        if len(row) != len(COLUMNS):
            raise CsvFormatError(f"line {line}: expected {len(COLUMNS)} fields, got {len(row)}")
        raw_date, description, raw_amount, category = (cell.strip() for cell in row)
        try:
            day = date.fromisoformat(raw_date)
        except ValueError:
            raise CsvFormatError(f"line {line}: not a date: {raw_date!r}") from None
        try:
            amount = parse_amount(raw_amount)
        except MoneyError as error:
            raise CsvFormatError(f"line {line}: {error}") from None
        category = category.lower() or DEFAULT_CATEGORY
        transactions.append(Transaction(day, description, amount, category))
    return transactions


def load_file(path: str | Path) -> list[Transaction]:
    """Read a CSV export from disk."""
    return read_transactions(Path(path).read_text(encoding="utf-8"))
