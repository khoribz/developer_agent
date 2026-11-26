# Recurring payments

Status: planned, not implemented.

Users want to see their subscriptions and other monthly payments, and when
each one is due next.

## `find_recurring(transactions)`

Module: `ledger/recurring.py`.

```python
@dataclass(frozen=True)
class Recurring:
    description: str  # normalized, see below
    amount: int  # cents, negative, as in the transactions
    count: int  # number of transactions in the group
    last_day: date  # date of the latest transaction in the group
    next_day: date  # when the next payment is expected


def find_recurring(transactions: Iterable[Transaction]) -> list[Recurring]: ...
```

Rules:

1. Only spending is considered (`amount < 0`). Income is ignored.
2. Transactions are grouped by normalized description and exact amount. The
   normalized description is lowercase, without leading and trailing
   whitespace, with every run of whitespace replaced by one space:
   `"  NETFLIX   Com "` becomes `"netflix com"`. Two transactions with the same
   description but different amounts are in different groups.
3. A group is recurring when it has at least 3 transactions and every gap
   between consecutive dates (sorted by date) is from 25 to 35 days
   inclusive. Two transactions on the same day give a gap of 0 days, so such
   a group is not recurring.
4. `next_day` is `last_day` plus one month: the same day number in the next
   month. If the next month has no such day, it is the last day of that month.
   Examples: 2026-01-31 → 2026-02-28, 2028-01-30 → 2028-02-29,
   2026-12-15 → 2027-01-15.
5. The result is sorted by `next_day`, then by `description`, then by
   `amount`. No recurring groups → an empty list.

## Command line

```bash
python -m ledger recurring data/sample.csv
```

Prints one line per recurring payment, in the order of `find_recurring`:

```text
2026-02-28 | netflix com | 15.99
```

The fields are `next_day` in ISO format, the normalized description and the
amount as a positive number formatted by `ledger.money.format_amount`,
separated by `" | "`. When there are no recurring payments, it prints
`no recurring payments`. The exit code is 0. A file that cannot be read is
reported like in the other commands: `error: ...` on stderr, exit code 1.
