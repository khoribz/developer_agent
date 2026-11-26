import pytest
from ledger.budget import BudgetStatus, LimitsFormatError, check_budgets, parse_limits


def test_parse_limits() -> None:
    text = "# monthly\nFood: 200.00\n\nhealth: 39  # gym\n"

    assert parse_limits(text) == {"food": 20000, "health": 3900}


def test_parse_limits_names_the_bad_line() -> None:
    with pytest.raises(LimitsFormatError, match="line 2"):
        parse_limits("food: 200\nrent 950\n")


def test_check_budgets() -> None:
    spending = {"food": 9000, "health": 3500, "travel": 50000, "rent": 100000}
    limits = {"food": 20000, "health": 3900, "rent": 95000, "books": 3000}

    assert check_budgets(spending, limits) == [
        BudgetStatus("books", 3000, 0, "ok"),
        BudgetStatus("food", 20000, 9000, "ok"),
        BudgetStatus("health", 3900, 3500, "warning"),
        BudgetStatus("rent", 95000, 100000, "over"),
    ]


def test_remaining() -> None:
    assert BudgetStatus("food", 20000, 9000, "ok").remaining == 11000
