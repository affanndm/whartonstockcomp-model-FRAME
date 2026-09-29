from decimal import Decimal

import pytest

from frame.goal_engine.funded_ratio import calculate_funded_ratio


def test_funded_ratio_is_protected_assets_divided_by_liability_pv() -> None:
    result = calculate_funded_ratio(Decimal("250000"), Decimal("200000"))
    assert result.funded_ratio == Decimal("1.25")
    assert result.protected_assets == Decimal("250000")
    assert result.liability_pv == Decimal("200000")


@pytest.mark.parametrize("assets", [Decimal(0), Decimal("100000")])
def test_zero_liability_is_explicitly_undefined(assets: Decimal) -> None:
    assert calculate_funded_ratio(assets, Decimal(0)).funded_ratio is None


@pytest.mark.parametrize(
    ("assets", "pv"),
    [(Decimal("-1"), Decimal(1)), (Decimal(1), Decimal("-1"))],
)
def test_negative_values_fail(assets: Decimal, pv: Decimal) -> None:
    with pytest.raises(ValueError):
        calculate_funded_ratio(assets, pv)
