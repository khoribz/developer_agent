"""Command line: python -m ledger <command> ..."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ledger.budget import LimitsFormatError, check_budgets, parse_limits
from ledger.importer import CsvFormatError, load_file
from ledger.models import Transaction
from ledger.money import format_amount
from ledger.recurring import find_recurring
from ledger.report import spending_by_month


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ledger")
    commands = parser.add_subparsers(dest="command", required=True)

    report = commands.add_parser("report", help="spending per month and category")
    report.add_argument("csv", help="bank CSV export")

    budget = commands.add_parser("budget", help="compare a month with the limits")
    budget.add_argument("csv", help="bank CSV export")
    budget.add_argument("limits", help="file with lines 'category: amount'")
    budget.add_argument("--month", required=True, help="YYYY-MM")

    recurring = commands.add_parser("recurring", help="monthly payments and when they are due")
    recurring.add_argument("csv", help="bank CSV export")
    return parser


def print_recurring(transactions: list[Transaction]) -> None:
    payments = find_recurring(transactions)
    if not payments:
        print("no recurring payments")
    for payment in payments:
        amount = format_amount(-payment.amount)
        print(f"{payment.next_day.isoformat()} | {payment.description} | {amount}")


def print_report(transactions: list[Transaction]) -> None:
    for month, categories in spending_by_month(transactions).items():
        print(month)
        for category, cents in categories.items():
            print(f"  {category:<16} {format_amount(cents):>12}")


def print_budget(transactions: list[Transaction], limits_path: str, month: str) -> int:
    try:
        limits = parse_limits(Path(limits_path).read_text(encoding="utf-8"))
    except (OSError, LimitsFormatError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    spending = spending_by_month(transactions).get(month, {})
    for status in check_budgets(spending, limits):
        print(
            f"{status.category:<16} {format_amount(status.spent):>12} "
            f"of {format_amount(status.limit):>12}  {status.state}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        transactions = load_file(args.csv)
    except (OSError, CsvFormatError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.command == "report":
        print_report(transactions)
        return 0
    if args.command == "recurring":
        print_recurring(transactions)
        return 0
    return print_budget(transactions, args.limits, args.month)
