from decimal import Decimal

import pytest

from frame.portfolio.weights import PortfolioWeights


def test_valid_portfolio_weights() -> None:
    weights = PortfolioWeights(weights={"core": Decimal("0.7"), "active": Decimal("0.3")})
    assert sum(weights.weights.values()) == 1


@pytest.mark.parametrize(
    "weights",
    [
        {},
        {"core": Decimal("0.7"), "active": Decimal("0.31")},
        {"core": Decimal("1.1"), "active": Decimal("-0.1")},
    ],
)
def test_invalid_weights_fail(weights: dict[str, Decimal]) -> None:
    with pytest.raises(ValueError):
        PortfolioWeights(weights=weights)


def test_validated_weights_cannot_be_mutated() -> None:
    source = {"core": Decimal("1")}
    weights = PortfolioWeights(weights=source)
    source["core"] = Decimal("0.5")
    assert weights.weights["core"] == 1
    with pytest.raises(TypeError):
        weights.weights["core"] = Decimal("0.5")
