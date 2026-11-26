import pytest

from developer_agent.budget import estimate_cost
from developer_agent.settings import ModelPrice
from developer_agent.types import Usage

PRICE = ModelPrice(input=1.0, cached_input=0.1, output=10.0)


@pytest.mark.parametrize(
    ("cached", "expected"),
    [
        (None, 1.0 + 5.0),
        (0, 1.0 + 5.0),
        (400_000, 0.6 + 0.04 + 5.0),
        (1_000_000, 0.1 + 5.0),
    ],
)
def test_cost_charges_cached_tokens_at_cached_price(cached: int | None, expected: float) -> None:
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=500_000, cached_tokens=cached)

    assert estimate_cost(usage, PRICE) == pytest.approx(expected)
