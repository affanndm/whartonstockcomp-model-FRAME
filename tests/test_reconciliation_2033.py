"""Prove the pre/post-payment reserve views describe one economic position.

The same January 1, 2033 curve values both views. A due-now $50k bill is
removed only after payment; nine future bills remain on that valuation date.
"""

from decimal import Decimal

import pytest

from frame.case.liabilities import FlatDiscountCurve
from frame.case.models import CaseConfiguration, ClientCase
from frame.case.reconciliation import OperatingReconciliation2033, reconcile_operating_2033


def reconcile(client: ClientCase, wealth: str, rate: str = "0.04") -> OperatingReconciliation2033:
    """Convert text inputs exactly and call production reconciliation logic."""
    return reconcile_operating_2033(
        client, Decimal(wealth), FlatDiscountCurve(annual_rate=Decimal(rate))
    )


def test_due_now_and_remaining_periods(case_configuration: CaseConfiguration) -> None:
    result = reconcile(case_configuration.long_term, "600000")
    assert result.liability_count_before_payment == 10
    assert result.liability_count_after_payment == 9
    assert result.immediate_operating_payment == Decimal("50000")
    assert result.pre_payment_liability_pv - result.remaining_liability_pv == pytest.approx(
        Decimal("50000"), abs=Decimal("1e-20")
    )
    # At 0%, the nine later payments are exactly nine whole-year obligations.
    zero_rate = reconcile(case_configuration.long_term, "600000", "0")
    assert zero_rate.remaining_liability_pv == Decimal("450000")
    assert zero_rate.pre_payment_reserve == Decimal("500000")


def test_remaining_payments_use_2033_valuation_periods(
    case_configuration: CaseConfiguration,
) -> None:
    # Future 2034-2042 bills are one through nine years away from Jan 2033.
    result = reconcile(case_configuration.long_term, "600000", "0.25")
    expected = sum(
        (Decimal("50000") / Decimal("1.25") ** period for period in range(1, 10)),
        Decimal(0),
    )
    assert result.remaining_liability_pv == pytest.approx(expected, abs=Decimal("1e-20"))


@pytest.mark.parametrize("wealth", ["0", "40000", "300000", "600000", "1000000"])
def test_payment_and_surplus_reconcile(case_configuration: CaseConfiguration, wealth: str) -> None:
    # Vary wealth above and below the reserve: subtracting $50k from both
    # wealth and required protection cannot change potential surplus.
    result = reconcile(case_configuration.long_term, wealth)
    assert result.portfolio_after_payment == Decimal(wealth) - Decimal("50000")
    assert result.pre_payment_surplus == pytest.approx(
        result.post_payment_surplus, abs=Decimal("1e-20")
    )
    assert result.pre_payment_surplus >= 0
    if Decimal(wealth) < result.pre_payment_reserve:
        assert result.pre_payment_surplus == 0
    assert "flat rate" in result.discount_convention_metadata


def test_no_wins_input_and_deterministic(case_configuration: CaseConfiguration) -> None:
    # No random generator or competition account enters this calculation.
    first = reconcile(case_configuration.long_term, "600000")
    second = reconcile(case_configuration.long_term, "600000")
    assert first == second
    assert "wins" not in reconcile_operating_2033.__code__.co_varnames
    assert "pnl" not in reconcile_operating_2033.__code__.co_varnames


def test_invalid_portfolio_value_fails(case_configuration: CaseConfiguration) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        reconcile(case_configuration.long_term, "-1")
