from datetime import date

import pytest
from ledger.importer import CsvFormatError, read_transactions
from ledger.models import Transaction

HEADER = "date,description,amount,category\n"


def test_reads_rows() -> None:
    text = HEADER + "2025-11-03,Rent,-950.00,housing\n2025-11-01,Salary,3200,income\n"

    assert read_transactions(text) == [
        Transaction(date(2025, 11, 3), "Rent", -95000, "housing"),
        Transaction(date(2025, 11, 1), "Salary", 320000, "income"),
    ]


def test_empty_category_is_uncategorized() -> None:
    [item] = read_transactions(HEADER + "2025-11-18,Bookshop,-12.00,\n")

    assert item.category == "uncategorized"


def test_category_is_lowercase() -> None:
    [item] = read_transactions(HEADER + "2025-11-09,Grocery Store,-77.30,Food\n")

    assert item.category == "food"


def test_skips_blank_lines() -> None:
    text = HEADER + "\n2025-11-03,Rent,-950.00,housing\n\n"

    assert len(read_transactions(text)) == 1


def test_quoted_amount_with_thousands_separator() -> None:
    [item] = read_transactions(HEADER + '2025-11-01,Salary,"3,200.00",income\n')

    assert item.amount == 320000


def test_rejects_wrong_header() -> None:
    with pytest.raises(CsvFormatError, match="line 1"):
        read_transactions("day,text,sum\n")


def test_error_names_the_line_of_the_file() -> None:
    text = HEADER + "2025-11-03,Rent,-950.00,housing\n2025-11-04,Cafe,lots,food\n"

    with pytest.raises(CsvFormatError, match="line 3"):
        read_transactions(text)
