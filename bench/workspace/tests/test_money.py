import pytest
from ledger.money import MoneyError, format_amount, parse_amount


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("12.50", 1250),
        ("-3", -300),
        ("1,234.56", 123456),
        (" 7.5 ", 750),
        ("0.05", 5),
    ],
)
def test_parse_amount(text: str, cents: int) -> None:
    assert parse_amount(text) == cents


@pytest.mark.parametrize("text", ["", "abc", "1.234", "--1", "1.2.3"])
def test_parse_amount_rejects_bad_text(text: str) -> None:
    with pytest.raises(MoneyError):
        parse_amount(text)


@pytest.mark.parametrize(
    ("cents", "text"),
    [(1250, "12.50"), (-5, "-0.05"), (123456, "1,234.56"), (0, "0.00")],
)
def test_format_amount(cents: int, text: str) -> None:
    assert format_amount(cents) == text
