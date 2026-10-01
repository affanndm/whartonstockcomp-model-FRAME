"""Deterministic liability valuation and funded-status accounting.

All values here are Decimal and represent the mandatory operating schedule,
not an investment-return forecast or an approved reserve policy.
"""

from datetime import date
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from frame.case.models import DatedCashFlow


class DiscountCurve(Protocol):
    """Provide discount factors for whole January-to-January periods.

    The protocol lets later work supply a different approved curve without
    changing the dated-liability accounting or 2033 reconciliation.
    """

    @property
    def reference(self) -> str: ...

    def discount_factor(self, years: int) -> Decimal: ...


class FlatDiscountCurve(BaseModel):
    """Illustrative annual-effective flat rate, not an approved reserve curve."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    annual_rate: Decimal = Field(gt=Decimal("-1"))

    @model_validator(mode="after")
    def validate_rate(self) -> "FlatDiscountCurve":
        if not self.annual_rate.is_finite():
            raise ValueError("discount rate must be finite")
        return self

    @property
    def reference(self) -> str:
        return f"illustrative annual-effective flat rate {self.annual_rate}"

    def discount_factor(self, years: int) -> Decimal:
        if years < 0:
            raise ValueError("discount periods cannot be negative")
        # A January 1 payment due today has years=0 and factor=1. Future
        # payments use whole January-to-January annual effective periods.
        return Decimal(1) / (Decimal(1) + self.annual_rate) ** years


class LiabilitySchedule(BaseModel):
    """Ordered mandatory payments represented as negative cash flows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cash_flows: tuple[DatedCashFlow, ...]

    @model_validator(mode="after")
    def validate_schedule(self) -> "LiabilitySchedule":
        # One dated operating bill per year is the current case contract.
        # Rejecting duplicates protects the reserve from double counting.
        if any(flow.category != "operating_payment" for flow in self.cash_flows):
            raise ValueError("liability schedule accepts operating payments only")
        dates = [flow.date for flow in self.cash_flows]
        if dates != sorted(set(dates)):
            raise ValueError("liability dates must be unique and increasing")
        return self


class CashFlowPV(BaseModel):
    """One included bill, its whole-year exponent, and positive PV magnitude."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    due_date: date
    nominal_amount: Decimal
    years_to_payment: int
    present_value: Decimal


class LiabilityValuationResult(BaseModel):
    """Auditable baseline PV and every included payment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valuation_date: date
    curve_reference: str
    per_cash_flow: tuple[CashFlowPV, ...]
    total_pv: Decimal


def discount_cash_flow(flow: DatedCashFlow, valuation_date: date, curve: DiscountCurve) -> Decimal:
    """Return signed PV of one future or due-now January 1 cash flow.

    Liability reporting negates the signed result to show a positive amount;
    the discount helper itself preserves the original contribution/outflow sign.
    """
    _validate_valuation_date(valuation_date)
    if flow.date < valuation_date:
        raise ValueError("cannot discount a past cash flow")
    # This exponent is an integer because both dates must be January 1.
    return flow.amount * curve.discount_factor(flow.date.year - valuation_date.year)


def value_liabilities(
    schedule: LiabilitySchedule, valuation_date: date, curve: DiscountCurve
) -> LiabilityValuationResult:
    """Value all payments due on or after valuation date, before due-day payment."""
    _validate_valuation_date(valuation_date)
    # The due-date payment stays in the schedule until it is actually paid.
    # The reconciliation layer removes the 2033 payment after that event.
    values = tuple(
        CashFlowPV(
            due_date=flow.date,
            nominal_amount=-flow.amount,
            years_to_payment=flow.date.year - valuation_date.year,
            present_value=-discount_cash_flow(flow, valuation_date, curve),
        )
        for flow in schedule.cash_flows
        if flow.date >= valuation_date
    )
    # A past bill is excluded by the filter; a bill due today is included with
    # years_to_payment=0. This is the pre-payment valuation convention.
    return LiabilityValuationResult(
        valuation_date=valuation_date,
        curve_reference=curve.reference,
        per_cash_flow=values,
        total_pv=sum((item.present_value for item in values), Decimal(0)),
    )


def _validate_valuation_date(valuation_date: date) -> None:
    """Keep whole-year exponents meaningful; midyear curves are future work."""
    if valuation_date.month != 1 or valuation_date.day != 1:
        raise ValueError("foundation valuation dates must be January 1")


class FundedRatioResult(BaseModel):
    """Protected assets compared with the same-date PV of remaining payments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protected_assets: Decimal
    liability_pv: Decimal
    funded_ratio: Decimal | None


def calculate_funded_ratio(protected_assets: Decimal, liability_pv: Decimal) -> FundedRatioResult:
    """Return an accounting ratio, not a probability of funding all payments."""
    if not protected_assets.is_finite() or protected_assets < 0:
        raise ValueError("protected assets must be finite and nonnegative")
    if not liability_pv.is_finite() or liability_pv < 0:
        raise ValueError("liability PV must be finite and nonnegative")
    # No liability means there is no meaningful denominator, even when assets
    # are positive. None is clearer than an invented infinite funded ratio.
    ratio = None if liability_pv == 0 else protected_assets / liability_pv
    return FundedRatioResult(
        protected_assets=protected_assets, liability_pv=liability_pv, funded_ratio=ratio
    )
