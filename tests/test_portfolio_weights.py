"""Verify generic candidate weights are valid and immutable after checking.

These weights are a software primitive, not an authorized FRAME allocation.
The V1 configuration enforces a stricter exact-sum rule separately.
"""

from decimal import Decimal

import pytest

from frame.portfolio import PortfolioWeights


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
    # A frozen dataclass alone would still expose a mutable nested dictionary.
    # The caller's later mutation must not alter the validated allocation.
    source = {"core": Decimal("1")}
    weights = PortfolioWeights(weights=source)
    source["core"] = Decimal("0.5")
    assert weights.weights["core"] == 1
    with pytest.raises(TypeError):
        weights.weights["core"] = Decimal("0.5")
