# ledger

A small library and command line tool for personal finances. It reads the CSV
export of a bank account, builds monthly spending reports and compares spending
with budget limits.

## Layout

| Path | What it does |
|---|---|
| `ledger/models.py` | `Transaction`: one line of a bank statement |
| `ledger/money.py` | Amounts as integer cents: parsing and formatting |
| `ledger/importer.py` | Reading the bank's CSV export |
| `ledger/report.py` | Spending per month and category |
| `ledger/budget.py` | Budget limits per category and their state |
| `ledger/cli.py` | Command line: `python -m ledger <command> ...` |
| `docs/` | Specifications of planned features |
| `data/` | Sample files |
| `tests/` | pytest suite |

## Conventions

- Amounts are integers in cents. Spending is negative, income is positive.
- Categories are lowercase.
- Months are written as `YYYY-MM`, for example `2026-03`.

## Usage

```bash
python -m ledger report data/sample.csv
python -m ledger budget data/sample.csv data/limits.txt --month 2025-11
```

## Tests

```bash
python -m pytest -q
```
