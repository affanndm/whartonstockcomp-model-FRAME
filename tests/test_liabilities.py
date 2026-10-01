"""Check annual-effective PV timing and the funded-ratio edge cases.

The 2033 payment is still due immediately before it is paid, so it must be
included at period zero in a January 1, 2033 valuation.
"""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from frame.case.liabilities import (
    FlatDiscountCurve,
    LiabilitySchedule,
    calculate_funded_ratio,
    discount_cash_flow,
    value_liabilities,
)
from frame.case.models import CaseConfiguration, DatedCashFlow


def schedule_from_case(case_configuration: CaseConfiguration) -> LiabilitySchedule:
    """Use actual guarded operating bills rather than a test-only schedule."""
    return LiabilitySchedule(cash_flows=case_configuration.long_term.operating_obligations)


def test_zero_rate_equals_nominal_remaining(case_configuration: CaseConfiguration) -> None:
    schedule = schedule_from_case(case_configuration)
    curve = FlatDiscountCurve(annual_rate=Decimal(0))
    assert value_liabilities(schedule, date(2027, 1, 1), curve).total_pv == Decimal("500000")
    # On January 1, 2033 the first $50k bill is still unpaid and included.
    assert value_liabilities(schedule, date(2033, 1, 1), curve).total_pv == Decimal("500000")
    assert value_liabilities(schedule, date(2034, 1, 1), curve).total_pv == Decimal("450000")
    assert value_liabilities(schedule, date(2043, 1, 1), curve).total_pv == 0


def test_rate_increase_lowers_positive_liability_pv(
    case_configuration: CaseConfiguration,
) -> None:
    schedule = schedule_from_case(case_configuration)
    low = value_liabilities(
        schedule, date(2027, 1, 1), FlatDiscountCurve(annual_rate=Decimal("0.02"))
    )
    high = value_liabilities(
        schedule, date(2027, 1, 1), FlatDiscountCurve(annual_rate=Decimal("0.06"))
    )
    assert Decimal(0) < high.total_pv < low.total_pv < Decimal("500000")
    assert len(high.per_cash_flow) == 10
    assert high.per_cash_flow[0].years_to_payment == 6
    assert high.per_cash_flow[-1].years_to_payment == 15


def test_four_percent_case_pv_regression(case_configuration: CaseConfiguration) -> None:
    # This locks the reviewed timing and annual-rate convention, not a
    # recommendation to actually use 4% for a protected reserve.
    result = value_liabilities(
        schedule_from_case(case_configuration),
        date(2027, 1, 1),
        FlatDiscountCurve(annual_rate=Decimal("0.04")),
    )
    assert result.total_pv.quantize(Decimal("0.01")) == Decimal("333328.26")


def test_single_cash_flow_uses_annual_effective_beginning_of_year_timing() -> None:
    flow = DatedCashFlow(
        date=date(2033, 1, 1),
        amount=Decimal("-50000"),
        category="operating_payment",
        timing="beginning_of_year",
    )
    curve = FlatDiscountCurve(annual_rate=Decimal("0.25"))
    # One period: -50,000 / 1.25 = -40,000; on the due date: no discount.
    assert discount_cash_flow(flow, date(2032, 1, 1), curve) == Decimal("-40000")
    assert discount_cash_flow(flow, date(2033, 1, 1), curve) == Decimal("-50000")
    with pytest.raises(ValueError, match="past"):
        discount_cash_flow(flow, date(2034, 1, 1), curve)


def test_invalid_rate_or_valuation_date_fails(case_configuration: CaseConfiguration) -> None:
    with pytest.raises(ValidationError):
        FlatDiscountCurve(annual_rate=Decimal("-1"))
    with pytest.raises(ValueError, match="January 1"):
        value_liabilities(
            schedule_from_case(case_configuration),
            date(2027, 12, 31),
            FlatDiscountCurve(annual_rate=Decimal(0)),
        )


def test_schedule_rejects_wrong_category(case_configuration: CaseConfiguration) -> None:
    with pytest.raises(ValidationError):
        LiabilitySchedule(cash_flows=case_configuration.long_term.contributions)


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
